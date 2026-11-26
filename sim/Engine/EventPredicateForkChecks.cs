using System.Diagnostics;
using System.Runtime.InteropServices;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Sim.Engine;

/// <summary>PRIVATE validation truth only. Child official predicate outputs are NEVER
/// used as public facts or posterior input. Parent calls only audited public rules.</summary>
public static class EventPredicateForkChecks
{
    [DllImport("libc")]static extern int fork();
    [DllImport("libc")]static extern int waitpid(int pid,out int status,int options);
    [DllImport("libc")]static extern int kill(int pid,int signal);
    [DllImport("libc")]static extern void _exit(int status);
    public static object Check(RunDriver driver,string output,int sequence) {
        var events=ModelDb.AllEvents.Where(e=>e.GetType().GetMethod(nameof(EventModel.IsAllowed))!.DeclaringType!=typeof(EventModel))
            .DistinctBy(e=>e.Id).OrderBy(e=>e.GetType().Name=="LuminousChoir"?1:0).ThenBy(e=>e.Id.Entry).ToArray();
        var expected=events.Select(e=>PublicObservationLedger.PublicEligibility(e,driver.State)).ToArray();
        string Hash()=>FutureSampling.Digest(new{hidden=FutureSampling.Hidden(driver),odds=FutureSampling.AliasAudit(driver)});
        string parent=Hash();Directory.CreateDirectory(output);string file=Path.Combine(output,$"predicate_{sequence}.json");
        int pid=fork();if(pid<0)throw new Exception("predicate verification fork failed");
        if(pid==0) {
            Console.SetOut(TextWriter.Null);Console.SetError(TextWriter.Null);
            try {
                var rows=new List<object>();
                for(int i=0;i<events.Length;i++) {
                    string before=Hash();bool actual=events[i].IsAllowed(driver.State);
                    rows.Add(new{name=events[i].GetType().Name,id=events[i].Id.Entry,
                        target16=AuditedEventPredicates.Target16.Contains(events[i].GetType().Name),expected=expected[i].allowed,actual,
                        matched=expected[i].allowed==null?(bool?)null:expected[i].allowed==actual,
                        generatorUnchanged=before==Hash(),basis=expected[i].basis});
                }
                var rooms=(MegaCrit.Sts2.Core.Rooms.RoomSet)FutureSampling.Field(driver.State.Act.GetType(),"_rooms").GetValue(driver.State.Act)!;
                File.WriteAllText(file,FutureSampling.J(new{status="PRIVATE_CHILD_TRUTH_NOT_PUBLIC_OBSERVATIONS",rows,
                    eventCursorBefore=rooms.eventsVisited,eventOrder=rooms.events.Select(e=>e.Id.Entry).ToArray(),
                    note="event cursor/order are independent diagnostic truth ONLY; never passed to component sampler"}));_exit(0);
            }catch(Exception ex){File.WriteAllText(file,FutureSampling.J(new{error=ex.ToString()}));_exit(250);}
        }
        var timer=Stopwatch.StartNew();int st=0;bool hung=false;
        while(waitpid(pid,out st,1)==0){if(timer.Elapsed.TotalSeconds>10){kill(pid,9);waitpid(pid,out st,0);hung=true;break;}Thread.Sleep(10);}
        bool parentUnchanged=parent==Hash();
        return new{sequence,pid,hung,status=st,parentUnchanged,seconds=timer.Elapsed.TotalSeconds,file};
    }
}
